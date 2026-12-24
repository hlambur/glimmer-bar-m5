"""A standalone, denied-by-default JSContext with no bridge, I/O, or subprocesses."""

import ctypes as ct
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolate

os.nice(10)
j = ct.CDLL("/System/Library/Frameworks/JavaScriptCore.framework/JavaScriptCore")
p = ct.c_void_p


def api(name, restype, *types):
    f = getattr(j, name)
    f.restype = restype
    f.argtypes = types
    return f


new = api("JSGlobalContextCreate", p, p)
release = api("JSGlobalContextRelease", None, p)
string = api("JSStringCreateWithUTF8CString", p, ct.c_char_p)
drop = api("JSStringRelease", None, p)
text = api("JSValueToStringCopy", p, p, p, ct.POINTER(p))
length = api("JSStringGetMaximumUTF8CStringSize", ct.c_size_t, p)
copy_string = api("JSStringGetUTF8CString", ct.c_size_t, p, p, ct.c_size_t)
run = api("JSEvaluateScript", p, p, p, p, p, ct.c_int, ct.POINTER(p))


def evaluate(source):
    ctx = new(None)
    code = string(source.encode("utf-8"))
    error = p()
    result = run(ctx, code, None, None, 1, ct.byref(error))
    drop(code)
    value = text(ctx, error.value or result, None)
    if not value:
        raise RuntimeError("Conversion failed")
    n = min(12288, length(value))
    buf = ct.create_string_buffer(n)
    copy_string(value, buf, n)
    s = buf.value.decode("utf-8", "replace")
    drop(value)
    release(ctx)
    if error.value:
        return dict(ok=False, kind="JavaScriptError", detail=s[:320])
    return dict(ok=True, answer=s)


if __name__ == "__main__":
    isolate.lock()
    if "--probe" in sys.argv:
        print(json.dumps(isolate.probe()))
        print(
            json.dumps(
                evaluate(
                    "JSON.stringify([1+2,typeof require,typeof process,typeof fetch,typeof console,typeof $])"
                )
            )
        )
        print(json.dumps(evaluate("const x = ;")))
    else:
        payload = json.loads(sys.stdin.buffer.read())
        print(json.dumps(evaluate(payload["script"])))
