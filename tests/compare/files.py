"""Reading Parquet, Arrow and CSV files with names: the same data must give the same bytes as from .npy or plain CSV.
Needs pyarrow, polars and duckdb, which can be in a folder on PYTHONPATH. `files.py all` tries every combination."""
import csv, decimal, itertools
from concurrent.futures import ThreadPoolExecutor
import common
from common import *
try: import pyarrow as pa, pyarrow.parquet as pq, pyarrow.feather, polars as pl, duckdb
except ImportError as e: print(f"skipped, {e}: bad 0"); sys.exit()

full = common.only == "all"
r = np.random.default_rng(5)


def report(name, ok, note=""):
    counts["ok" if ok else "bad"] += 1
    if not ok or not name.startswith("file "): print(f"{name:52s}", "OK " if ok else "BAD", "" if ok else note)


def orge(*a, fails=False):
    p = subprocess.run([B, *map(str, a)], capture_output=True, text=True)
    if (p.returncode != 0) != fails: raise RuntimeError(f"{a[:3]}: {p.stderr[-300:].strip()}")
    return p.stderr if fails else p.stdout


def numbers(n, nulls):
    m = (r.random(n) < nulls) if nulls else None
    A = lambda v, t=None: pa.array(v, type=t, mask=m)
    out = {}
    for k in "int8 int16 int32 int64 uint8 uint16 uint32 uint64".split():
        out[k] = A(r.integers(np.iinfo(k).min, np.iinfo(k).max, n, dtype=k, endpoint=True))
    out["small"], out["step"], out["same"] = A(r.integers(0, 50, n)), A(np.arange(n) * 3 - 7), A(np.full(n, 7))
    out["f16"], out["f32"], out["f64"] = A(r.normal(size=n).astype("f2")), A(r.normal(size=n).astype("f4")), A(r.normal(size=n) * 1e3)
    out["few"], out["bool"], out["runs"] = A(r.integers(0, 9, n) / 7.0), A(r.random(n) < 0.3), A(np.repeat(r.random(n // 100 + 1) < 0.5, 100)[:n])
    out["odd"] = A(np.resize(np.array([np.nan, 0.0, -0.0, 1e-300, 1e-40, 3.4e38, 16777217.0, 0.1]), n))
    for p, s in ((9, 2), (18, 6), (30, 4)):
        v = [decimal.Decimal(int(x)).scaleb(-s) for x in r.integers(-(10 ** min(p, 18)) + 1, 10 ** min(p, 18), n)]
        out[f"dec{p}"] = pa.array([None if m is not None and m[i] else x for i, x in enumerate(v)], pa.decimal128(p, s))
    out["date"] = A(r.integers(-10000, 30000, n).astype("M8[D]"))
    for u in ("s", "ms", "us", "ns"): out["ts_" + u] = A(r.integers(-(10**9), 2 * 10**9, n).astype("M8[s]").astype(f"M8[{u}]") + np.timedelta64(1, u))
    out["time_ms"], out["time_us"] = A(r.integers(0, 86399999, n).astype("i4")).cast(pa.time32("ms")), A(r.integers(0, 86399999999, n)).cast(pa.time64("us"))
    return pa.table(out)


def words(n, nulls):
    m = lambda: (r.random(n) < nulls) if nulls else None
    w = ["red", "green", "blau", "tím", "", "a b", "赤", "long" * 5000]
    pick = lambda k, f: pa.array([f(int(i)) for i in r.integers(0, k, n)], pa.string(), mask=m())
    return pa.table({"few": pick(8, lambda i: w[i]), "many": pick(100000, lambda i: f"user/{i:07d}/x"), "x": pa.array(r.normal(size=n).astype("f4")), "one": pick(1, lambda i: "only"),
                     "dic": pick(3, lambda i: w[i]).dictionary_encode(), "large": pick(5, lambda i: w[i]).cast(pa.large_string())})


def floats(a):
    """What orge promises for each type: days since 1970, seconds since 1970 or since midnight, otherwise the value."""
    a = pa.concat_arrays(a.chunks) if a.num_chunks else pa.array([], a.type)
    t, miss = a.type, np.asarray(a.is_null())
    unit = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}
    whole = lambda w: np.asarray(a.cast(pa.int64() if w == 64 else pa.int32()).fill_null(0)).astype("f8")
    if pa.types.is_decimal(t): v = np.array([0.0 if x is None else float(int(x.scaleb(t.scale, decimal.Context(prec=60)))) / 10.0**t.scale for x in a.to_pylist()], "f8")
    elif pa.types.is_date(t): v = whole(32)
    elif pa.types.is_timestamp(t) or pa.types.is_time(t): v = whole(t.bit_width) / unit[t.unit]
    elif pa.types.is_boolean(t): v = np.asarray(a.fill_null(False))
    else: v = np.array(a.fill_null(0) if a.null_count else a)
    v = v.astype("f4"); v[miss] = np.nan
    return v


def same(name, path, table):
    """Converts the file and the reference, which must become the same .orgedata file."""
    base, names = T + name, table.column_names
    try:
        if "few" in names and "many" in names:
            cells = [["" if x is None else str(x) if isinstance(x, str) else repr(float(x)) for x in table[c].to_pylist()] for c in names]
            open(base + ".csv", "w", newline="").write("".join(",".join(row) + "\n" for row in zip(*cells)))
            ref = [f"data={base}.csv", "label_column=none", "text_features=0,1,3,4,5"]
        else:
            np.save(base + ".npy", np.ascontiguousarray(np.stack([floats(table[c]) for c in names], 1))); ref = [f"data={base}.npy"]
        orge("convert", *ref, "feature_names=" + ",".join(names), f"out={base}.b.orgedata"); orge("convert", f"data={path}", *(["ignore=l,m,ll"] if "nested" in name else []), f"out={base}.a.orgedata")
        ok = open(base + ".a.orgedata", "rb").read() == open(base + ".b.orgedata", "rb").read()
        return name, ok, "the values differ"
    except RuntimeError as e: return name, False, str(e)
    finally:
        for e in (".csv", ".npy", ".a.orgedata", ".b.orgedata"):
            if os.path.exists(base + e): os.remove(base + e)


jobs = []
def add(name, table, write, end=".parquet"):
    write(T + name + end); jobs.append((name, T + name + end, table))


def some(*lists):
    """All combinations, or a few in which every value comes up."""
    if full: return list(itertools.product(*lists))
    return [tuple(x[(i + i // len(x) * j) % len(x)] for j, x in enumerate(lists)) for i in range(max(map(len, lists)))]


def add_arrow(tag, t):
    for codec, e in some([None, "lz4", "zstd"], [".arrow", ".arrows"]):
        def ipc(p):
            with (pa.ipc.new_file if e == ".arrow" else pa.ipc.new_stream)(p, t.schema, options=pa.ipc.IpcWriteOptions(compression=codec, emit_dictionary_deltas=False)) as w: w.write_table(t, max_chunksize=1700)
        add(f"pyarrow_{tag}_{e[1:]}_{codec}", t, ipc, e)
    add(f"pyarrow_{tag}_feather", t, lambda p: pa.feather.write_feather(t, p), ".feather")


def polars_arrow(tag, t):
    f = pl.from_arrow(t)
    for codec in ("uncompressed", "lz4", "zstd"): add(f"polars_{tag}_ipc_{codec}", t, lambda p: f.write_ipc(p, compression=codec, record_batch_size=1300), ".arrow")
    add(f"polars_{tag}_stream", t, lambda p: f.write_ipc_stream(p), ".arrows")


con = duckdb.connect()
for n, nulls in ((5000, 0), (5000, 0.2), (1, 0), (0, 0), (300, 1.0)):
    t, tag = numbers(n, nulls), f"{n}_{nulls}"
    write = lambda d, **kw: lambda p: pq.write_table(d, p, **{"row_group_size": 2000, "data_page_size": 3000, **kw})
    for codec, v, dic in some(["none", "snappy", "gzip", "zstd", "lz4"], ["1.0", "2.0"], [True, False]):
        add(f"pyarrow_{tag}_{codec}_{v}_{dic}", t, write(t, compression=codec, data_page_version=v, use_dictionary=dic))
    whole = t.select([c for c in t.column_names if pa.types.is_integer(t[c].type) or pa.types.is_temporal(t[c].type)])
    split = t.drop_columns(["bool", "runs", "uint8", "uint16", "int8", "int16"]); flags = t.select(["bool", "runs"])
    for v in ("1.0", "2.0"):
        for name, d, e in (("delta", whole, "DELTA_BINARY_PACKED"), ("split", split, "BYTE_STREAM_SPLIT"), ("rle", flags, "RLE")):
            add(f"pyarrow_{tag}_{name}_{v}", d, write(d, use_dictionary=False, column_encoding={c: e for c in d.column_names}, data_page_version=v))
    d = t.select(["ts_s", "ts_us", "ts_ns"]); add(f"pyarrow_{tag}_int96", d, write(d, use_deprecated_int96_timestamps=True))
    d = t.select(["dec9", "dec18", "dec30"]); add(f"pyarrow_{tag}_decimals", d, write(d, store_decimal_as_integer=True))
    add_arrow(tag, t)
    # Types that not all of the libraries have.
    d = t.drop_columns(["ts_s", "f16", "time_ms"]); polars_arrow(tag, d); f = pl.from_arrow(d); con.register(f"d{len(jobs)}", d); view = f"d{len(jobs)}"
    for codec, v in some(["uncompressed", "snappy", "gzip", "zstd", "lz4"], [1, 2]):
        add(f"polars_{tag}_{codec}_{v}", d, lambda p: f.write_parquet(p, compression=codec, row_group_size=1500, data_page_size=4000))
        add(f"duckdb_{tag}_{codec}_{v}", d, lambda p: con.execute(f"copy {view} to '{p}' (format parquet, codec '{'lz4_raw' if codec == 'lz4' else codec}', parquet_version 'V{v}', row_group_size 2048)"))
for n, nulls in ((3000, 0), (3000, 0.2), (1, 0), (40, 1.0)):
    t, tag = words(n, nulls), f"text{n}_{nulls}"
    plain = pa.table({c: t[c].cast(pa.string()) if c == "dic" else t[c] for c in t.column_names})
    for codec, v, dic in some(["none", "snappy", "zstd", "lz4"], ["1.0", "2.0"], [True, False]):
        add(f"pyarrow_{tag}_{codec}_{v}_{dic}", t, lambda p: pq.write_table(t, p, compression=codec, data_page_version=v, use_dictionary=dic, row_group_size=1100, data_page_size=3000, dictionary_pagesize_limit=20000))
    for e, v in itertools.product(("DELTA_BYTE_ARRAY", "DELTA_LENGTH_BYTE_ARRAY"), ("1.0", "2.0")):
        add(f"pyarrow_{tag}_{e}_{v}", plain, lambda p: pq.write_table(plain, p, use_dictionary=False, column_encoding={c: e for c in plain.column_names if c != "x"}, data_page_version=v, row_group_size=1100, data_page_size=3000))
    add_arrow(tag, t); polars_arrow(tag, t)
    add(f"polars_{tag}", t, lambda p: pl.from_arrow(t).write_parquet(p, row_group_size=700))
    con.register(f"w{len(jobs)}", t); view = f"w{len(jobs)}"
    for v in ("V1", "V2"): add(f"duckdb_{tag}_{v}", t, lambda p: con.execute(f"copy {view} to '{p}' (format parquet, parquet_version '{v}', row_group_size 2048)"))
# Members of structs are columns of their own; other nested columns can be left out.
inner = pa.array([None if i % 7 == 0 else {"u": None if i % 5 == 0 else i, "in": {"v": i / 2}} for i in range(4000)], pa.struct([("u", pa.int32()), ("in", pa.struct([("v", pa.float64())]))]))
flat = {"x": pa.array(range(4000)), "s.u": pa.array([None if i % 7 == 0 or i % 5 == 0 else i for i in range(4000)]), "s.in.v": pa.array([None if i % 7 == 0 else i / 2 for i in range(4000)]), "z": pa.array(range(4000))}
deep = pa.table({"x": flat["x"], "l": pa.array([[i, None] if i % 3 else None for i in range(4000)]), "s": inner, "m": pa.array([[("k", i)] for i in range(4000)], pa.map_(pa.string(), pa.int64())), "ll": pa.array([[{"p": "q"}]] * 4000), "z": flat["z"]})
add("nested", pa.table(flat), lambda p: pq.write_table(deep, p, row_group_size=900)); add("nested_v2", pa.table(flat), lambda p: pq.write_table(deep, p, data_page_version="2.0", data_page_size=500))
add("nested_arrow", pa.table(flat), lambda p: pa.feather.write_feather(deep, p, chunksize=900), ".arrow")
with ThreadPoolExecutor(4) as ex:
    for name, ok, note in ex.map(lambda j: same(*j), jobs): report("file " + name, ok, note)
print(len(jobs), "files")

# Training and prediction with columns by name.
n = 6000
X = r.normal(size=(n, 3)).astype("f4"); X[r.random((n, 3)) < 0.05] = np.nan
kind = np.array(["x", 'say "hi"', "a,b", "two\nlines", ""])[r.integers(0, 5, n)]
y = (np.nan_to_num(X[:, 0]) + (kind == "x") + r.normal(size=n) * 0.3 > 0).astype("f4")
q = np.sort(r.integers(0, 300, n)) + (1 << 53)
t = pa.table({"a": X[:, 0], "b": X[:, 1], "price": y, "c": X[:, 2], "kind": kind, "w": r.random(n).astype("f4"), "q": q})
cut = 4500
def write(name, d):
    pq.write_table(d, f"{T}{name}.parquet", row_group_size=1000)
    with open(f"{T}{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(d.column_names)
        w.writerows(zip(*[["" if isinstance(v, float) and v != v else repr(np.float32(v).item()) if isinstance(v, float) else v for v in d[c].to_pylist()] for c in d.column_names]))
pa.feather.write_feather(t.slice(0, cut), T + "train.arrow", chunksize=1000); write("train", t.slice(0, cut)); write("test", t.slice(cut)); write("mixed", t.slice(cut).select(["kind", "q", "c", "b", "a"])); write("short", t.slice(cut).select(["kind", "b"]))
for name in ("test", "mixed", "short"): pa.feather.write_feather(pq.read_table(f"{T}{name}.parquet"), f"{T}{name}.arrow")
np.save(T + "X.npy", X[:cut]); np.save(T + "y.npy", y[:cut]); np.save(T + "w.npy", np.asarray(t["w"])[:cut]); np.save(T + "Xt.npy", X[cut:])
o = ["objective=binary:logistic", "rounds=5", "max_depth=4", "nthread=4"]
say = {}
for e, more in (("parquet", []), ("arrow", []), ("csv", ["header=1"])):
    roles = ["label_column=price", "weight_column=w", *more]
    text = ["text_features=kind"] if more else []
    say[e] = orge("train", f"data={T}train.{e}", *roles, *text, "ignore=q", f"eval.data={T}test.{e}", *o, f"model_out={T}{e}.json")
    for name in ("test", "mixed"): orge("predict", f"model={T}{e}.json", f"data={T}{name}.{e}", *more, f"out={T}{name}.{e}.npy")
    report(f"{e}: columns in another order", (np.load(f"{T}test.{e}.npy") == np.load(f"{T}mixed.{e}.npy")).all())
    s = orge("predict", f"model={T}{e}.json", f"data={T}short.{e}", *more, fails=True); report(f"{e}: missing features", "`a`, `c`" in s, s)
    s = orge("train", f"data={T}train.{e}", *more, "label_column=prize", *text, *o, fails=True); report(f"{e}: unknown label", "`prize`" in s and "`price`" in s, s)
    orge("train", f"data={T}train.{e}", *roles, "ignore=q,kind", *o, f"model_out={T}n.{e}.json")
    orge("train", f"data={T}train.{e}", "label_column=price", "qid_column=q", *more, "ignore=kind,w", "objective=rank:ndcg", "rounds=3", f"model_out={T}q.{e}.json")
    if e == "csv": write("train", t.slice(0, cut).drop_columns(["kind"]))
    orge("train", f"data={T}train.{e}", *roles, "ignore=q" if more else "ignore=q,kind", "batch_mb=1", *o, f"model_out={T}b.{e}.json")
load = lambda f: open(T + f, "rb").read()
# Files with bins, made from each format. Later data takes the cuts, and its columns are found by name.
write("train", t.slice(0, cut))
for e, more, text in (("parquet", [], []), ("arrow", [], []), ("csv", ["header=1"], ["text_features=kind"])):
    roles = ["label_column=price", "weight_column=w", *more]
    orge("convert", f"data={T}train.{e}", *roles, *text, "ignore=q", "bins=1", f"out={T}{e}.orgedata")
    for name in ("test", "mixed"):
        orge("convert", f"data={T}{name}.{e}", *roles, f"like={T}{e}.orgedata", f"out={T}{name}.{e}.orgedata"); orge("predict", f"model={T}{e}.json", f"data={T}{name}.{e}.orgedata", f"out={T}bins.npy")
        report(f"{e}: prediction from bins, {name}", (np.load(T + "bins.npy") == np.load(f"{T}test.{e}.npy")).all())
    told = orge("train", f"data={T}{e}.orgedata", f"eval.data={T}test.{e}.orgedata", *o, f"model_out={T}bins.json"); report(f"{e}: the same model from bins", load("bins.json") == load(f"{e}.json") and told == say[e], told)
    s = orge("convert", f"data={T}short.{e}", *more, f"like={T}{e}.orgedata", f"out={T}none.orgedata", fails=True); report(f"{e}: missing features for bins", "`a`, `c`" in s, s)
    orge("convert", f"data={T}mixed.{e}", *more, *text, "ignore=q", "bins=1", f"out={T}other.orgedata"); s = orge("predict", f"model={T}{e}.json", f"data={T}other.orgedata", fails=True); report(f"{e}: another order in a file with bins", "another order" in s, s)
report("the same model from Parquet, Arrow and CSV", load("parquet.json") == load("csv.json") == load("arrow.json") and say["parquet"] == say["csv"] == say["arrow"], str(say))
report("the same ranking model", load("q.parquet.json") == load("q.csv.json") == load("q.arrow.json"))
orge("train", f"data={T}X.npy", f"label={T}y.npy", f"weight={T}w.npy", "feature_names=a,b,c", *o, f"model_out={T}npy.json")
for e in ("parquet", "arrow", "csv"):
    report(f"the same model from .npy and {e}", load("npy.json") == load(f"n.{e}.json")); report(f"the same model from batches of {e}", load("npy.json") == load(f"b.{e}.json"))
print(counts); sys.exit(counts["bad"] > 0)
