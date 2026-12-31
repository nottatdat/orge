#!/bin/sh
# build.sh: makes src/orge/liborge.so from orge's source, by default the project around this directory (ORGE_SRC names another).
#
# `orge-c` with a dash is the package in capi/ with both C interfaces, orge_* and ol_* (capi/learn). `orge_c` with an underscore, as for the library for C, is only the first.
#
# --lto thin is what blood itself takes for a shared library, but not for a static one. Without it, orge's predictions took 17 % longer
# and the training of orge.ensemble.HistGradientBoosting* 4 %; with `full`, the predictions of these took 40 % longer.
#
# The last step links with cc and not with blood, for two reasons:
# - nopack-relative-relocs: the library then needs glibc 2.34 and not 2.36.
# - x86-64-v3: this mark makes the system's loader refuse an older processor with a message; without it, the program would crash.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$HOME/.blood/bin:$PATH"
mkdir -p "$here/.build"
cd "${ORGE_SRC:-$here/..}"
blood build orge-c --release --lto thin --emit staticlib --emit-header "$here/.build/orge.h" -o "$here/.build/liborge.a"
printf '{ global: orge_*; ol_*; blood_thread_enter; blood_thread_leave; blood_last_trap_code; blood_last_trap_msg; blood_cdylib_last_trap; local: *; };\n' > "$here/.build/exports"
cc -shared -o "$here/.build/liborge.so" -Wl,--whole-archive "$here/.build/liborge.a" -Wl,--no-whole-archive -Wl,--gc-sections \
    -Wl,--version-script="$here/.build/exports" -Wl,-z,nopack-relative-relocs -Wl,-z,x86-64-v3 -Wl,-z,now -Wl,-z,defs -Wl,-soname,liborge.so -s -lm -lpthread -ldl
mv "$here/.build/liborge.so" "$here/src/orge/liborge.so"
