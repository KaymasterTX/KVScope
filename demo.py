"""Inspect an archived experiment using only the Python standard library."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
audit = runpy.run_path(str(HERE / "verify.py"))
FORMATS = audit["FORMATS"]
SINGLES = audit["SINGLES"]


def read_archive():
    data = (HERE / "r79.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != audit["PIN"]:
        raise ValueError("Archive SHA-256 mismatch")
    return json.loads(data)


def inspect(group, case, fmt, show_scores):
    k = str(group["donor"])
    old, new = group["words"][0], group["words"][3 + int(k)]
    arms = case["arms"]
    out = audit["compare"](group, case, fmt)
    print(f"\n{group['person']} | {old} -> {new} | angle {case['angle']:.2f} | layout {case['layout']}")
    print(f"{fmt} isolated observations: {out['mismatches']}/30 differing coordinates")
    print(f"Identical records: {out['partition']}  |  Fixed-cache margin error bound: {out['bound']:.8f}")
    print(f"{'Readout':<18} {'P':>10} {'M':>10} {'T':>10}")
    for label, key in [("Baseline", "00"), ("Key only", k+"0"), ("Value only", "0"+k),
                       ("Joint (fixed)", k+k), ("Recompute", "full")]:
        top = [group["words"][group["ids"].index(arms[a][key]["top"])] for a in "PMT"]
        print(f"{label:<18}" + "".join(f" {token:>10}" for token in top))
    print(f"\nJoint logit margin = score({new}) - score({old})")
    for a in "PMT":
        row = arms[a][k+k]
        p = math.exp(max(row["logits"]) - row["logZ"])
        print(f"{a}  {audit['margin'](group, row):+.7f}  top-token probability {p:.2%}")
    if show_scores:
        print("\nAxis    Word                  P               M               T")
        for axis in SINGLES:
            for i, word in enumerate(group["words"]):
                vals = [audit["quantize"](arms[a][axis]["logits"][i], fmt) for a in "PMT"]
                flag = " *" if len(set(vals)) > 1 else ""
                print(f"{axis}  {word:>8}" + "".join(f"  {v:>14.10g}" for v in vals) + flag)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["Nick", "Mike", "all"], default="Nick")
    p.add_argument("--angle", type=float)
    p.add_argument("--layout", type=int, choices=range(4))
    p.add_argument("--format", choices=FORMATS, default="FP16")
    p.add_argument("--scores", action="store_true", help="Print 30 isolated measurements per case.")
    args = p.parse_args()
    data = read_archive()
    print(f"{data['model']} | FP32 forward passes | archived results")
    n = 0
    for g in data["groups"]:
        if args.case not in {g["person"], "all"}:
            continue
        layout = args.layout
        angle = args.angle
        if args.case != "all":
            if layout is None:
                layout = {"Nick": 0, "Mike": 2}[args.case]
            if angle is None:
                angle = {"Nick": .58, "Mike": .43}[args.case]
        for c in g["cases"]:
            if layout is not None and c["layout"] != layout:
                continue
            if angle is not None and c["angle"] != angle:
                continue
            inspect(g, c, args.format, args.scores)
            n += 1
    if n == 0:
        p.error("No such case. Nick has 0.28, 0.43, 0.50 and 0.58. Mike has 0.28 and 0.43.")


if __name__ == "__main__":
    main()
