"""Deny-by-default macOS sandbox for a single grader child. Trusted bootstrap."""

import ctypes
import errno
import json
import os
import resource
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CANARY = str(Path(__file__).resolve())


def lock():
    if sys.platform != "darwin" or sys.flags.optimize:
        raise RuntimeError("Use macOS with assertions")
    if not os.path.isfile(CANARY):
        raise RuntimeError("Missing canary")
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        print(
            "Worker used",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            file=sys.stderr,
        )
    lib = ctypes.CDLL("/usr/lib/libsandbox.dylib", use_errno=True)
    init = lib.sandbox_init
    init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p)]
    init.restype = ctypes.c_int
    err = ctypes.c_char_p()
    # No filesystem access, networking, process creation, Mach/IPCs or exec.
    rules = "(version 1) (deny default (with no-log))"
    cpu = 90 if "--large-range" in sys.argv else 22
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    resource.setrlimit(resource.RLIMIT_NOFILE, (20, 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if init(rules.encode(), 0, ctypes.byref(err)):
        raise RuntimeError(("Could not sandbox", err.value))
    try:
        os.open(CANARY, os.O_RDONLY)
    except OSError as e:
        if e.errno not in (errno.EACCES, errno.EPERM):
            raise
    else:
        raise RuntimeError("File read not denied")


def probe():
    def fork():
        child = os.fork()
        if not child:
            os._exit(87)
        os.waitpid(child, 0)

    def net():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))

    tests = {
        "read": lambda: os.open(CANARY, os.O_RDONLY),
        "write": lambda: os.open(
            "harmless-create-probe.tmp", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
        ),
        "fork": fork,
        "network-bind": net,
        "directory": lambda: os.listdir("."),
    }
    results = {}
    for name, call in tests.items():
        try:
            call()
        except OSError as e:
            if e.errno not in (errno.EACCES, errno.EPERM):
                raise
            results[name] = e.strerror
        else:
            raise RuntimeError("Canary was allowed " + name)
    return results


if __name__ == "__main__":
    lock()
    print(json.dumps(probe()))
