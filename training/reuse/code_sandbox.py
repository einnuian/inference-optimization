"""Evaluate a Python completion in a fresh WASI guest with no project files.

Pass the complete frozen HumanEval prompt plus the model's raw continuation.
The host compiles only the pinned WebAssembly module, never the Python text.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import secrets
import selectors
import subprocess
import sys
import tempfile
import zipfile

RELEASE = "https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.2/python-3.15.2-wasi_sdk-33.zip"
DIGEST = "b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888"
RUNTIME = "51.0.0"
FUEL = 12_000_000_000
MEMORY = 256*1024*1024
DEADLINE = 12.
LIMIT = 256*1024
STATUSES = {"pass", "syntax", "fail", "runtime", "fuel", "trap", "timeout", "early_exit", "output_limit"}

# A successful module exit alone cannot demonstrate that check() ran.
GUEST = r'''
import sys, random
_emit = sys.stdout.write
random.seed(42)
_model = {"__name__": "__candidate__"}
_test = {"__name__": "__checks__"}
try:
    exec(compile(%r, "candidate.py", "exec"), _model)
    exec(compile(%r, "tests.py", "exec"), _test)
    _test["check"](_model[%r])
except (SyntaxError, IndentationError):
    _status = "syntax"
except AssertionError:
    _status = "fail"
except BaseException:
    _status = "runtime"
else:
    _status = "pass"
_emit("\n"+%r+_status+"\n")
'''


def prepare(archive, folder):
    """Map only the guest standard library. Keep inputs and outputs in memory."""
    payload = archive.read_bytes()
    if hashlib.sha256(payload).hexdigest() != DIGEST:
        raise ValueError("Unexpected CPython WASI archive")
    folder.mkdir()
    with zipfile.ZipFile(BytesIO(payload)) as files:
        for item in files.namelist():
            if item.startswith("lib/") and item.endswith(".py"):
                if ".." in Path(item).parts or Path(item).is_absolute():
                    raise ValueError("Invalid standard library entry")
                file = folder/item
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(files.read(item))
        (folder/"lib/python3.15/lib-dynload").mkdir(exist_ok=True)
        return files.read("python.wasm")


def program(source, checks, name, marker):
    if not name.isidentifier() or not source or not checks or not marker:
        raise ValueError("Missing source, tests, entry point or completion marker")
    script = GUEST % (source, checks, name, marker)
    if len(script.encode()) > LIMIT:
        raise ValueError("Unexpectedly large program")
    return script


class Engine:
    def __init__(self, wasm, folder):
        import wasmtime as w
        if version("wasmtime") != RUNTIME:
            raise ValueError("Use the pinned Wasmtime runtime")
        self.folder = folder
        config = w.Config()
        config.consume_fuel = True
        config.wasm_threads = False
        self.engine = w.Engine(config)
        self.module = w.Module(self.engine, wasm)
        self.linker = w.Linker(self.engine)
        self.linker.define_wasi()

    def call(self, source, checks, name):
        import wasmtime as w
        marker = secrets.token_hex(24)
        script = program(source, checks, name, marker)
        data = bytearray()
        def receive(buf):
            if len(data) <= LIMIT:
                data.extend(buf[:LIMIT+1-len(data)])
            return len(buf)
        with w.Store(self.engine) as state:
            wasi = w.WasiConfig()
            wasi.argv = ["python", "-B", "-S", "-P", "-c", script]
            wasi.env = [("PYTHONHOME", "/"), ("PYTHONHASHSEED", "42")]
            wasi.preopen_dir(str(self.folder), "/", fs_mutable=False)
            wasi.stdout_custom = receive
            state.set_wasi(wasi)
            state.set_limits(memory_size=MEMORY, instances=1, memories=1)
            state.set_fuel(FUEL)
            try:
                vm = self.linker.instantiate(state, self.module)
                vm.exports(state)["_start"](state)
            except w.ExitTrap as err:
                if err.code:
                    return "early_exit"
            except w.Trap as err:
                return "fuel" if err.trap_code == w.TrapCode.OUT_OF_FUEL else "trap"
        if len(data) > LIMIT:
            return "output_limit"
        found = [s for s in ("pass", "syntax", "fail", "runtime")
                 if ("\n"+marker+s+"\n").encode() in data]
        return found[0] if len(found) == 1 else "early_exit"


def serve(archive, folder):
    engine = Engine(prepare(archive, folder), folder)
    if engine.call("def f(x): return x+1", "def check(f): assert f(2)==3", "f") != "pass":
        raise RuntimeError("Guest startup failed")
    if engine.call("def f(x): return x", "def check(f): assert f(2)==3", "f") != "fail":
        raise RuntimeError("Guest assertion test failed")
    print("ready", flush=True)
    for line in sys.stdin:
        print(engine.call(*json.loads(line)), flush=True)


def response(proc, seconds):
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        if not selector.select(seconds):
            return None
    result = proc.stdout.readline().strip()
    if not result:
        raise RuntimeError("Isolated interpreter stopped before returning a result")
    return result


@contextmanager
def isolated(archive, *, timeout=DEADLINE):
    """Use a fresh instance per response and a process deadline for blocking calls."""
    with tempfile.TemporaryDirectory(prefix="hpml-wasi-") as root:
        current = None
        def stop():
            nonlocal current
            if current:
                if current.poll() is None:
                    current.kill()
                current.wait()
                current.stdin.close()
                current.stdout.close()
                current = None
        def test(source, checks, name):
            nonlocal current
            program(source, checks, name, "preflight")
            if current is None:
                folder = Path(root)/secrets.token_hex(8)
                current = subprocess.Popen([sys.executable, "-B", "-m", "training.reuse.code_sandbox",
                                            str(archive), str(folder)], stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, text=True)
                if response(current, 90.) != "ready":
                    raise RuntimeError("The WASI worker failed qualification")
            current.stdin.write(json.dumps([source, checks, name])+"\n")
            current.stdin.flush()
            status = response(current, timeout)
            if status is None:
                stop()
                return "timeout"
            if status not in STATUSES:
                raise RuntimeError("Unrecognized test status")
            return status
        try:
            yield test
        finally:
            stop()


if __name__ == "__main__":
    serve(Path(sys.argv[1]), Path(sys.argv[2]))
