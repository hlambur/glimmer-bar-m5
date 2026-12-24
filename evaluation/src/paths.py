"""Keep all mutable run data away from the published measurements."""

import os
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
EVAL = SRC.parent
ROOT = EVAL.parent
RUN = os.environ.get("M5_EVAL_NAME", "local")
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", RUN):
    raise ValueError("Use a simple run name, e.g. m5-test-1.")
BASE = EVAL / "runs" / RUN
CACHE = EVAL / "cache"
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT))


def init():
    if not __debug__:
        raise RuntimeError("Assertions are required for evaluation.")
    for sub in ("work", "plan", "logs", "data", "results", "grading"):
        (BASE / sub).mkdir(parents=True, exist_ok=True)
