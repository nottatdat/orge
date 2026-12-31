"""Tests of the ClickHouse functions, on a server of their own: clickhouse_test.py [name ...]. PROGRAM= selects another build of the program."""
import signal, sys, threading, time, traceback
from clickhouse_server import *
from common import *

tests = {}
def test(f): tests[f.__name__] = f; return f

FOUR, MAP = "[a, b, c, d]", "map('a', toString(a), 'b', toString(b), 'c', toString(c), 'd', toString(d))"
PROGRAM = os.environ.get("PROGRAM", f"{ROOT}/.build/orge-clickhouse")


def error(sql, part, **settings):
    code, out, err = ask(sql, check=False, **settings)
    assert code and part in err, f"expected `{part}` for {sql[:120]}: {code} {out[:80]} {err[:400]}"


def train(query, args, structure="model String"):
    return f"executable('orge-clickhouse train {args}', 'Native', '{structure}', ({query}))"


def model(name, query, args): ask(f"INSERT INTO FUNCTION file('orge_models/{name}', 'RawBLOB', 'model String') SELECT model FROM {train(query, args)} SETTINGS engine_file_truncate_on_insert = 1")


def column(sql, **settings): return np.array(ask(sql, **settings).split("\n"), np.float32)


def csv_of(query):
    path = f"{HOME}/user_files/{len(os.listdir(HOME + '/user_files'))}.csv"
    with open(path, "w") as f: f.write(ask(query).replace("\t", ",").replace("\\N", "") + "\n")
    return path


def cli_predict(name, csv, output="value", **more):
    orge("predict", f"model={MODELS}/{name}", f"data={csv}", f"out={csv}.npy", f"output={output}", *[f"{k}={v}" for k, v in more.items()])
    return np.load(csv + ".npy")


def setup():
    ask("""CREATE TABLE t ENGINE = MergeTree ORDER BY i AS SELECT number AS i, if(cityHash64(i, 9) % 9 = 0, NULL, cityHash64(i, 1) % 1000 / 1000) AS a, toFloat32(cityHash64(i, 2) % 1000 / 1000) AS b,
        toInt32(cityHash64(i, 3) % 7) AS c, toDecimal32(cityHash64(i, 4) % 1000 / 100, 2) AS d, [NULL, 'red', 'green', 'blue'][1 + cityHash64(i, 5) % 4] AS s, CAST(s, 'LowCardinality(Nullable(String))') AS low,
        toUInt8(ifNull(a, 0) + b * c > 1.5) AS y2, toUInt8(cityHash64(i, 6) % 3) AS y3, ifNull(a, 1) - c + toFloat64(d) AS y, intDiv(i, 10) AS g, 1 + i % 3 AS w FROM numbers(20000) SETTINGS allow_suspicious_low_cardinality_types = 1""")
    model("four.ubj", "SELECT i, a, b, c, d, y2 FROM t", "label=y2 order=i objective=binary:logistic rounds=5")
    model("text", "SELECT i, s, a, y2 FROM t", "label=y2 order=i objective=binary:logistic rounds=5 cat_encoding=ctr")


@test
def training():
    """Models equal the command's, byte for byte."""
    cases = [("y", "a, b, c, d", (), "rounds=8"), ("y2", "a, b, c, d", (), "rounds=8 objective=binary:logistic subsample=0.5 seed=7"), ("y3", "a, b, c, d", (), "rounds=5 objective=multi:softprob num_class=3"),
             ("y2", "s, a, c", [0], "rounds=5 objective=binary:logistic"), ("y2", "a, s, c", [1], "rounds=5 objective=binary:logistic cat_encoding=ctr"), ("y2", "s, c", [0], "rounds=5 objective=binary:logistic grow_policy=symmetric")]
    for label, cols, texts, p in cases:
        csv = csv_of(f"SELECT {label}, {cols} FROM t ORDER BY i")
        f = cli_train(csv, dict(x.split("=") for x in p.split()), texts, feature_names=cols.replace(" ", ""))
        want = open(f, "rb").read()
        for q in (f"SELECT i, {label}, {cols} FROM t", f"SELECT i, {label}, {cols} FROM t ORDER BY cityHash64(i)", f"SELECT i, {label}, {cols.replace('s', 'low AS s')} FROM t" if texts else ""):
            if not q: continue
            model("x", q, f"label={label} order=i {p}")
            assert open(f"{MODELS}/x", "rb").read() == want, (p, q)
    csv = csv_of("SELECT y3, a, b, c, d FROM t ORDER BY i"); np.save(csv + ".g.npy", np.full(2000, 10, np.uint32))
    f = cli_train(csv, {"objective": "rank:ndcg", "rounds": 5}, feature_names="a,b,c,d", group=csv + ".g.npy")
    model("x", "SELECT i, g, y3, a, b, c, d FROM t", "label=y3 order=i group=g objective=rank:ndcg rounds=5"); assert open(f"{MODELS}/x", "rb").read() == open(f, "rb").read(), "ranking"
    np.save(csv + ".w.npy", (1 + np.arange(20000) % 3).astype(np.float32))
    f = cli_train(csv, {"rounds": 5}, feature_names="a,b,c,d", weight=csv + ".w.npy")
    model("x", "SELECT i, w, y3, a, b, c, d FROM t", "label=y3 order=i weight=w rounds=5"); assert open(f"{MODELS}/x", "rb").read() == open(f, "rb").read(), "weights"
    # one model for each value of a column
    ask(f"CREATE TABLE parts ENGINE = MergeTree ORDER BY k AS SELECT * FROM {train('SELECT toString(i % 300) AS k, a, b, c, y FROM t', 'by=k label=y rounds=2 nthread=1', 'k String, model String')}")
    assert ask("SELECT count(), uniqExact(model) FROM parts") == "300\t300"
    model("x", "SELECT a, b, c, y FROM t WHERE i % 300 = 17", "label=y rounds=2 nthread=1"); assert ask("SELECT hex(model) FROM parts WHERE k = '17'") == open(f"{MODELS}/x", "rb").read().hex().upper()
    model("x3", "SELECT i, a, y FROM t", "label=y order=i rounds=3"); model("x7", "SELECT i, a, y FROM t", "label=y order=i rounds=7")
    model("x34", "SELECT i, a, y FROM t", f"label=y order=i rounds=4 model=x3 models={MODELS}")
    assert ask("SELECT sum(orge_predict('x34', [a]) = orge_predict('x7', [a])) FROM t") == "20000"


@test
def prediction():
    csv = csv_of("SELECT y2, a, b, c, d FROM t ORDER BY i"); want = cli_predict("four.ubj", csv, feature_names="a,b,c,d")
    for block in (1000, 2048, 2049, 65409):
        assert np.array_equal(column(f"SELECT orge_predict('four', {FOUR}) FROM t ORDER BY i", max_block_size=block), want), block
    assert np.array_equal(column(f"SELECT orge_predict_map('four', {MAP}) FROM t ORDER BY i"), want)
    assert np.array_equal(column(f"SELECT orge_predict((SELECT model FROM file('orge_models/four.ubj', 'RawBLOB', 'model String')), {FOUR}) FROM t ORDER BY i"), want)
    for output in ("value", "margin", "contribs", "approx_contribs", "interactions", "leaf"):
        got = np.array([json_list(x) for x in ask(f"SELECT orge_predict_list('four', {FOUR}, '{output}') FROM t WHERE i < 3000 ORDER BY i").split("\n")], np.float32)
        assert np.array_equal(got, cli_predict("four.ubj", csv, output, feature_names="a,b,c,d").reshape(20000, -1)[:3000]), output
    for n in (1, 2): assert np.array_equal(column(f"SELECT orge_predict('four', {FOUR}) FROM t WHERE i < {n} ORDER BY i"), want[:n])
    assert ask(f"SELECT count(orge_predict('four', {FOUR})) FROM t WHERE i < 0") == "0"
    # text features, and models that change from row to row
    csv = csv_of("SELECT y2, s, a FROM t ORDER BY i"); q = cli_predict("text.orge" if os.path.exists(f"{MODELS}/text.orge") else "text", csv, text_features="0", feature_names="s,a")
    got = column("SELECT orge_predict_map(if(i % 2 = 0, 'text', 'four'), map('s', s, 'more', 'x', 'a', toString(a), 'b', toString(b), 'c', toString(c), 'd', toString(d))) FROM t WHERE i < 500 ORDER BY i")
    assert np.array_equal(got[::2], q[:500:2]) and np.array_equal(got[1::2], want[1:500:2])


def json_list(s): return [float(x) for x in s.strip("[]").split(",")]


@test
def errors():
    for f, part in {"'../four'": "letters", "'/etc/passwd'": "letters", "'.hidden'": "letters", "''": "letters", "'a/b'": "letters", "'four\\0'": "letters", "'none'": "no model", "'{abc'": "orge"}.items(): error(f"SELECT orge_predict({f}, [1., 2., 3., 4.])", part if part != "orge" else "expected")
    open(f"{HOME}/outside", "wb").write(open(f"{MODELS}/four.ubj", "rb").read())
    os.symlink(f"{HOME}/outside", f"{MODELS}/link"); os.mkdir(f"{MODELS}/folder"); os.mkfifo(f"{MODELS}/pipe")
    for f in ("link", "folder", "pipe"): error(f"SELECT orge_predict('{f}', [1., 2., 3., 4.])", "no model")
    error("SELECT orge_predict('four', [1., 2., 3.])", "features"); error("SELECT orge_predict_map('four', map('a', '1'))", "`b`"); error("SELECT orge_predict_map('four', map('a', 'x', 'b', '1', 'c', '1', 'd', '1'))", "not a number")
    error("SELECT orge_predict_list('four', [1., 2., 3., 4.], 'nonsense')", "unknown output"); error("SELECT orge_predict('four', 'x')", "")
    p = subprocess.Popen([".build/orge-clickhouse", "train"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p.stdin.write(bytes(1 << 22)); assert b"label=" in p.communicate()[1] and p.returncode == 1, "an error reads the input to its end"
    base = "SELECT i, a, b, y FROM t"
    for args, part in {"label=y etaa=1": "etaa", "label=y eta=x": "eta", "label=nope": "nope", "": "label", "label=y order=a": "order", "label=a": "label", "label=y rounds=0": "rounds", "label=y nonsense": "name=value",
                       "label=y model=../x models=" + MODELS: "letters"}.items(): error(f"SELECT length(model) FROM {train(base, args)}", part)
    error(f"SELECT length(model) FROM {train('SELECT [1, 2] AS l, y FROM t', 'label=y')}", "cast"); error(f"SELECT length(model) FROM {train('SELECT toUUID(NULL) AS u, y FROM t', 'label=y')}", "cast")
    assert ask(f"SELECT count() FROM {train('SELECT a, y FROM t WHERE i < 0', 'label=y')}") == "0"
    assert ask(f"SELECT count() FROM {train('SELECT a, y FROM t WHERE i = 1', 'label=y')}") == "1"
    assert ask("SELECT round(orge_predict('four', [1., 2., 3., 4.]), 3) > 0") == "1", "the pool works after errors"


@test
def max_categories():
    """The command's model; rare and unseen texts predict as missing ones. Without the option they are errors."""
    q = "SELECT i, 'k' || toString(toInt32(floor(30 * pow(cityHash64(i, 8) % 1000 / 1000, 3)))) AS k, a, y FROM t"
    csv = csv_of(f"SELECT y, k, a FROM ({q}) WHERE i < 15000 ORDER BY i"); p = "max_categories=5 rounds=8"
    f = cli_train(csv, dict(x.split("=") for x in p.split()), [0], feature_names="k,a"); model("limited", f"{q} WHERE i < 15000", f"label=y order=i {p}"); model("full", f"{q} WHERE i < 15000", "label=y order=i rounds=8")
    assert open(f"{MODELS}/limited", "rb").read() == open(f, "rb").read()
    kept = ask(f"SELECT k FROM ({q}) WHERE i < 15000 GROUP BY k ORDER BY count() DESC, k LIMIT 5").split("\n"); names = "(" + ", ".join(f"'{k}'" for k in kept) + ")"
    odd = f"(SELECT i, a, if(i % 9 = 0, 'new', k) AS k FROM ({q}) WHERE i >= 15000)"; assert int(ask(f"SELECT count() FROM {odd} WHERE k NOT IN {names}")) > 1000
    csv = csv_of(f"SELECT 0, k, a FROM {odd} ORDER BY i")
    for call, kind in (("orge_predict_map('limited', map('k', {}, 'a', toString(a)))", "value"), ("orge_predict_map_list('limited', map('k', {}, 'a', toString(a)), 'contribs')", "contribs")):
        a, b = (ask(f"SELECT {call.format(k)} FROM {odd} ORDER BY i") for k in ("k", f"if(k IN {names}, k, '')")); assert a == b, kind
        want = cli_predict("limited", csv, kind, text_features="0", feature_names="k,a"); assert np.array_equal(np.array([json_list(x) for x in a.split("\n")], np.float32).reshape(want.shape), want), kind
    error(f"SELECT count(orge_predict_map('full', map('k', k, 'a', toString(a)))) FROM {odd}", "`new`")
    error(f"SELECT length(model) FROM {train(q, 'label=y order=i max_categories=5 cat_encoding=ctr')}", "max_categories")


@test
def new_versions():
    """A model file that is replaced is noticed."""
    q = "SELECT orge_predict('v', [0.5])"; model("v", "SELECT i, a, y FROM t", "label=y order=i rounds=1"); a = ask(q)
    model("v", "SELECT i, a, y FROM t", "label=y order=i rounds=9"); assert ask(q) != a


@test
def clients():
    want = column(f"SELECT orge_predict('four', {FOUR}) FROM t ORDER BY i"); bad = []
    def work():
        try:
            for _ in range(5): assert np.array_equal(column(f"SELECT orge_predict('four', {FOUR}) FROM t ORDER BY i"), want); assert ask(f"SELECT length(model) FROM {train('SELECT a, y FROM t', 'label=y rounds=2 nthread=1')}") != ""
        except Exception as e: bad.append(e)
    ts = [threading.Thread(target=work) for _ in range(8)]; [x.start() for x in ts]; [x.join() for x in ts]; assert not bad, bad[0]


def programs(): return [int(p) for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline") and HOME in open(f"/proc/{p}/cmdline").read() and "orge-clickhouse" in open(f"/proc/{p}/cmdline").read()]


@test
def cancel():
    q = f"SELECT length(model) FROM {train('SELECT i, a, b, c, d, y FROM t', 'label=y order=i rounds=100000 nthread=2')}"
    x = threading.Thread(target=ask, args=(q, False), kwargs={"query_id": "long"}); x.start(); time.sleep(14) # longer than command_read_timeout
    assert x.is_alive()
    t = time.time(); ask("KILL QUERY WHERE query_id = 'long' ASYNC"); x.join(60); print(f"    a killed training returned after {time.time() - t:.1f} s")
    for _ in range(150):
        left = [p for p in programs() if "train" in open(f"/proc/{p}/cmdline").read()]
        if not left: break
        time.sleep(0.2)
    print(f"    its program ended after {time.time() - t:.1f} s"); assert not left


@test
def memory():
    seen = []
    for k in range(40):
        ask(f"SELECT sum(orge_predict('four', {FOUR})), sum(orge_predict_map('four', {MAP})) FROM t")
        if k % 10 == 9: seen.append(max(int(open(f"/proc/{p}/statm").read().split()[1]) * 4 // 1024 for p in programs()))
    print("    MB of the largest program after 10, 20, ... queries:", seen); assert seen[-1] < seen[1] + 10


@test
def large_models():
    """A large model by its name costs the server nothing; by its bytes the query fails at the memory limit, and the server lives on."""
    model("large", "SELECT i, a, b, c, d, y FROM t", "label=y order=i rounds=1000 max_depth=8"); assert os.path.getsize(f"{MODELS}/large") > 3e6
    ask(f"SELECT sum(orge_predict('large', {FOUR})) FROM t", max_memory_usage=200000000)
    error(f"SELECT sum(orge_predict((SELECT model FROM file('orge_models/large', 'RawBLOB', 'model String')), {FOUR})) FROM t", "memory limit", max_memory_usage=500000000)


@test
def files_for_groups():
    q = "SELECT toString(i % 3) AS k, i, a, b, y FROM t"
    ask(f"""INSERT INTO FUNCTION file('orge_models/{{_partition_id}}.ubj', 'Template', 'k String, model String') PARTITION BY 'part_' || k SELECT * FROM {train(q, 'by=k label=y order=i rounds=3', 'k String, model String')}
        SETTINGS format_template_row_format = '${{model:Raw}}', format_template_resultset_format = '${{data}}', format_template_rows_between_delimiter = ''""")
    for k in range(3):
        model("x", f"SELECT i, a, b, y FROM t WHERE i % 3 = {k}", "label=y order=i rounds=3"); assert open(f"{MODELS}/x", "rb").read() == open(f"{MODELS}/part_{k}.ubj", "rb").read()
        assert ask(f"SELECT sum(orge_predict('part_' || toString(i % 3), [a, b]) != orge_predict('part_{k}', [a, b])) FROM t WHERE i % 3 = {k}") == "0"


@test
def damaged_input():
    """The program itself, with damaged models and damaged blocks: exit with a message, never a signal."""
    r = np.random.default_rng(3); ask(f"SELECT 'four' AS model, CAST({FOUR}, 'Array(Nullable(Float64))') AS features FROM t LIMIT 20 INTO OUTFILE '{HOME}/block' FORMAT Native")
    ask(f"SELECT 'text' AS model, map('s', s, 'a', toString(a)) AS features FROM t LIMIT 20 INTO OUTFILE '{HOME}/block2' FORMAT Native")
    ask(f"SELECT * FROM t LIMIT 50 INTO OUTFILE '{HOME}/block3' FORMAT Native"); good, count = [open(f"{HOME}/{b}", "rb").read() for b in ("block", "block2", "block3")], {}
    os.makedirs(f"{HOME}/damaged", exist_ok=True)
    def damage(b):
        if r.random() < 0.3: return b[:r.integers(0, len(b))]
        b = bytearray(b)
        for k in r.integers(0, len(b), r.integers(1, 5)): b[k] = r.integers(0, 256)
        return bytes(b)
    for k in range(int(os.environ.get("DAMAGED", 400))):
        which = k % 5
        if which > 2:
            open(f"{HOME}/damaged/m", "wb").write(damage(open(f"{MODELS}/{'four.ubj' if which == 3 else 'text'}", "rb").read())); data, args = good[which - 3].replace(b"four", b"m   ").replace(b"\4m   ", b"\1m"), ["predict", f"models={HOME}/damaged"]
            if which == 4: data = data.replace(b"\4text", b"\1m")
        else: data, args = damage(good[which]), ["predict", f"models={MODELS}"] if which < 2 else ["train", "label=y", "rounds=2", "nthread=1"]
        p = subprocess.run([PROGRAM, *args], input=data, capture_output=True, timeout=60)
        assert p.returncode in (0, 1) and b"Sanitizer" not in p.stderr and b"runtime error" not in p.stderr, (args[0], p.returncode, p.stderr[-1500:], open(f"{HOME}/failed", "wb").write(data))
        count[args[0], which, p.returncode] = count.get((args[0], which, p.returncode), 0) + 1
    print("   ", count)


if __name__ == "__main__":
    server = start(); setup(); failed = 0
    for name in sys.argv[1:] or tests:
        t = time.time()
        try: tests[name](); print(f"ok     {name} {time.time() - t:.1f} s", flush=True)
        except Exception as e: failed += 1; print(f"FAILED {name}: {str(e)[:900]} (line {traceback.extract_tb(e.__traceback__)[1].lineno})", flush=True)
    stop(server); print("ClickHouse", "all passed" if not failed else f"{failed} failed"); sys.exit(failed > 0)
