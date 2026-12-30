# make            the DuckDB extension and the ClickHouse program, in .build/
# ORGE: orge's source; DUCKDB: a directory with duckdb.h and duckdb_extension.h of a DuckDB release
ORGE = ..
DUCKDB = .tools/duckdb-2.0.1/src
PYTHON = .tools/venv/bin/python
PLATFORM = linux_amd64
CFLAGS = -std=gnu11 -O2 -g -ffile-prefix-map=$(CURDIR)=. -Wall -Wextra -fPIC -fvisibility=hidden -Icommon -I.build -isystem $(DUCKDB)
COMMON = common/train.c common/model.c
# As python/native/build.sh: without the relative relocations that need glibc 2.36, and with a mark that makes the system's loader refuse an older processor with a message.
LINK = -Wl,--exclude-libs,ALL -Wl,-z,defs -Wl,-z,nopack-relative-relocs -Wl,-z,x86-64-v3 -Wl,-z,now

all: .build/orge.duckdb_extension .build/orge-clickhouse

.build/liborge.a: $(wildcard $(ORGE)/*.blood $(ORGE)/capi/*.blood)
	cd $(ORGE) && blood build orge_c --release --emit staticlib --emit-header $(CURDIR)/.build/orge.h -o $(CURDIR)/$@

# The command, from the same source, for the tests to compare with.
.build/orge: .build/liborge.a
	cd $(ORGE) && blood build orge_cli.main --release -o $(CURDIR)/$@

.build/orge.duckdb_extension: duckdb/orge_duckdb.c duckdb/footer.py $(COMMON) common/orge_sql.h .build/liborge.a
	$(CC) $(CFLAGS) $(EXTRA) -shared -o $@.tmp duckdb/orge_duckdb.c $(COMMON) .build/liborge.a $(LINK) -lm -lpthread -ldl
	python3 duckdb/footer.py $@.tmp $(PLATFORM) v1.5.6 v0.1.0
	mv $@.tmp $@

# Static, because ClickHouse runs programs where no shared library is visible.
.build/orge-clickhouse: clickhouse/orge_clickhouse.c clickhouse/native.c clickhouse/native.h $(COMMON) common/orge_sql.h .build/liborge.a
	$(CC) $(CFLAGS) $(EXTRA) -static -o $@ clickhouse/orge_clickhouse.c clickhouse/native.c $(COMMON) .build/liborge.a -lm -lpthread

# Correctness; the timings are in bench/ and run by hand.
test: all .build/orge
	$(PYTHON) tests/duckdb_test.py
	$(PYTHON) tests/first.py
	$(PYTHON) tests/clickhouse_test.py
	$(PYTHON) tests/examples.py

.build/sort_cost: bench/sort_cost.c common/train.c .build/liborge.a
	$(CC) $(CFLAGS) -o $@ bench/sort_cost.c .build/liborge.a -lm -lpthread

.PHONY: all test
