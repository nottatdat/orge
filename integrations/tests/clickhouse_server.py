"""A ClickHouse server for tests: on 127.0.0.1, with all its data in .tools/ch, started and stopped by the test."""
import atexit, os, shutil, signal, subprocess, time
from common import ROOT, DATA

BIN = f"{ROOT}/.tools/clickhouse/clickhouse-common-static-26.8.80.15/usr/bin/clickhouse"
HOME = f"{ROOT}/.tools/ch"
HTTP, TCP = 18123, 19000
MODELS = f"{HOME}/user_files/orge_models"


def start():
    shutil.rmtree(HOME, ignore_errors=True)
    for d in ("user_scripts", "user_files/orge_models", "tmp"): os.makedirs(f"{HOME}/{d}")
    shutil.copy(f"{ROOT}/.build/orge-clickhouse", f"{HOME}/user_scripts/")
    with open(f"{ROOT}/clickhouse/orge_function.xml") as f: xml = f.read()
    with open(f"{HOME}/orge_function.xml", "w") as f: f.write(xml.replace("/var/lib/clickhouse/user_files", f"{HOME}/user_files"))
    with open(f"{HOME}/config.xml", "w") as f: f.write(f"""<clickhouse>
  <logger><level>warning</level><log>{HOME}/log</log><errorlog>{HOME}/errlog</errorlog></logger>
  <listen_host>127.0.0.1</listen_host><http_port>{HTTP}</http_port><tcp_port>{TCP}</tcp_port>
  <path>{HOME}/data/</path><tmp_path>{HOME}/tmp/</tmp_path><user_files_path>{HOME}/user_files/</user_files_path><user_scripts_path>{HOME}/user_scripts/</user_scripts_path>
  <user_defined_executable_functions_config>{HOME}/*_function.xml</user_defined_executable_functions_config>
  <max_server_memory_usage>6000000000</max_server_memory_usage><mark_cache_size>100000000</mark_cache_size>
  <users><default><password></password><networks><ip>127.0.0.1</ip></networks><profile>default</profile><quota>default</quota><access_management>1</access_management></default></users>
  <profiles><default><max_threads>4</max_threads></default></profiles><quotas><default></default></quotas>
</clickhouse>""")
    server = subprocess.Popen([BIN, "server", f"--config-file={HOME}/config.xml"], cwd=HOME, stdout=subprocess.DEVNULL, stderr=open(f"{HOME}/stderr", "w"))
    atexit.register(stop, server)
    for _ in range(100):
        time.sleep(0.2)
        if server.poll() is not None: raise RuntimeError(open(f"{HOME}/stderr").read()[-2000:])
        if ask("SELECT 1", check=False)[0] == 0: return server
    raise RuntimeError("the server did not start")


def stop(server):
    if server.poll() is None:
        server.send_signal(signal.SIGTERM)
        try: server.wait(20)
        except subprocess.TimeoutExpired: server.kill(); server.wait()


def ask(sql, check=True, **settings):
    r = subprocess.run([BIN, "client", "--host=127.0.0.1", f"--port={TCP}", "-q", sql] + [f"--{k}={v}" for k, v in settings.items()], capture_output=True, text=True, errors="surrogateescape")
    if check and r.returncode: raise RuntimeError(r.stderr[-1500:])
    return r.stdout.strip() if check else (r.returncode, r.stdout.strip(), r.stderr)
