"""Shared by the tests: DuckDB with the extension, the orge command, and data."""
import os, subprocess, tempfile, duckdb, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ORGE = os.environ.get("ORGE", f"{ROOT}/.build/orge")
EXTENSION = os.environ.get("EXTENSION", f"{ROOT}/.build/orge.duckdb_extension")
DATA = f"{ROOT}/../.data"


def connect(path=":memory:", threads=4):
    db = duckdb.connect(path, config={"allow_unsigned_extensions": "true", "threads": threads})
    db.execute(f"LOAD '{EXTENSION}'")
    return db


def orge(*args):
    r = subprocess.run([ORGE, *args], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr)
    return r.stdout


def cli_train(csv, params, texts=(), **files):
    """Trains with the command; `csv` has the label first and no header. Like the integrations: XGBoost's format if it can hold the model."""
    args = [f"data={csv}", "verbose_eval=0"] + [f"{k}={v}" for k, v in params.items()] + [f"{k}={v}" for k, v in files.items()]
    if texts: args.append("text_features=" + ",".join(map(str, texts)))
    out = tempfile.mktemp()
    try: orge("train", *args, f"model_out={out}.ubj"); return out + ".ubj"
    except RuntimeError: orge("train", *args, f"model_out={out}.orge"); return out + ".orge"


ADULT = "age,workclass,fnlwgt,education,education_num,marital,occupation,relationship,race,sex,gain,loss,hours,country".split(",")
ADULT_TEXT = [1, 3, 5, 6, 7, 8, 9, 13]


def adult(db, name="adult", file="adult.data"):
    db.execute(f"""CREATE TABLE {name} AS SELECT row_number() OVER () AS id, (trim(rtrim(y, '.')) = '>50K')::INT AS y,
        {', '.join(f"nullif(trim({c}), '?') AS {c}" if i in ADULT_TEXT else c for i, c in enumerate(ADULT))}
        FROM read_csv('{DATA}/raw/{file}', header=false, skip={int(file.endswith('test'))}, names={ADULT + ['y']}, types={{{', '.join(f"'{c}': '{'VARCHAR' if i in ADULT_TEXT else 'INTEGER'}'" for i, c in enumerate(ADULT))}}})
        WHERE y IS NOT NULL""")


def struct(cols, prefix=""): return "{" + ", ".join(f"'{c}': {prefix}{c}" for c in cols) + "}"


def write_csv(db, query, path): db.execute(f"COPY ({query}) TO '{path}' (HEADER false, NULLSTR '')")
