"""Final baseline synthetic verification (single source of truth =
baseline.verify).

Run:  python tests/test_baseline.py   (or)   python -m pytest tests/
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from baseline.verify import run_all

RESULTS = run_all()


def _mk(name):
    def _t():
        assert RESULTS[name]["pass"], RESULTS[name]
    _t.__name__ = f"test_{name}"
    return _t


for _k in [k for k in RESULTS if not k.startswith("_")]:
    globals()[f"test_{_k}"] = _mk(_k)


if __name__ == "__main__":
    fails = 0
    for k, v in RESULTS.items():
        print(f"[{'PASS' if v['pass'] else 'FAIL'}] {k}: {v.get('detail', '')}")
        fails += not v["pass"]
    sys.exit(1 if fails else 0)
