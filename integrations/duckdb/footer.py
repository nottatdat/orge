"""Appends the footer that DuckDB expects at the end of an extension: footer.py FILE PLATFORM API_VERSION EXTENSION_VERSION."""
import sys

path, platform, api, version = sys.argv[1:]
fields = ["4", platform, api, version, "C_STRUCT", "", "", ""]
section = b"\0" + bytes([147, 4, 16]) + b"duckdb_signature" + bytes([128, 4])
with open(path, "ab") as f:
    f.write(section + b"".join(x.encode().ljust(32, b"\0") for x in reversed(fields)) + bytes(256))
