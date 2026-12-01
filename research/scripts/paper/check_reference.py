"""Compare numbers.json and drivers.json from the reproduction with the paper's (reference/).

Every number the paper quotes from the runs comes from these two files (the paper version audits the text against
them). Values match when equal after rounding to the paper's precision (default 0.05 absolute on percentages and
counts; --tol to change). Exit code 1 if any value differs or is missing.

usage: uv run python research/scripts/paper/check_reference.py [--out research/paper] [--tol 0.05]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def flat(x, key=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{key}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{key}[{i}]")
    else:
        yield key, x


def same(a, b, tol):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return abs(a - b) <= tol
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("AGML_BENCH_OUT", "research/paper"))
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()
    bad = total = 0
    for f in ("numbers.json", "drivers.json"):
        ref = dict(flat(json.load(open(os.path.join(HERE, "reference", f)))))
        new = dict(flat(json.load(open(os.path.join(ROOT, a.out, f)))))
        for k, v in ref.items():
            total += 1
            if k not in new:
                bad += 1
                print(f"MISSING {f}{k}  paper {v}")
            elif not same(v, new[k], a.tol):
                bad += 1
                print(f"DIFF    {f}{k}  paper {v}  now {new[k]}")
    print(f"{total - bad}/{total} values match the paper")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
