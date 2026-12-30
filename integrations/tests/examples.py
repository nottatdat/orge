"""Runs examples/*.sql and shows what they print."""
import shutil
from clickhouse_server import *
from common import *

os.chdir(DATA); db = connect()
for s in duckdb.extract_statements(open(f"{ROOT}/examples/duckdb.sql").read()):
    r = db.execute(s)
    if s.type == duckdb.StatementType.SELECT: print(r.fetchall())
start()
for f in ("adult.data", "adult.test"): shutil.copy(f"{DATA}/raw/{f}", f"{HOME}/user_files/")
print(ask(open(f"{ROOT}/examples/clickhouse.sql").read()))
