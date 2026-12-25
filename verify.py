"""Recompute the counterexample, including partial collisions, using just Python."""
import hashlib
import json
import math
import struct
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "r79.json"
PIN = "89e6f78f90f3970cf2d3ffdd63fbc858ec297abe2328675915eb0eb83ab2dd46"
SINGLES = ("00", "10", "20", "01", "02")
FORMATS = ("FP32", "FP16", "BF16", "D2", "D3")


def quantize(x, fmt):
    """Round the original binary32 number exactly once, using ties to even."""
    if fmt == "FP32":
        return x
    if fmt == "FP16":
        return struct.unpack(">e", struct.pack(">e", x))[0]
    if fmt == "BF16":
        u, = struct.unpack(">I", struct.pack(">f", x))
        u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
        return struct.unpack(">f", struct.pack(">I", u))[0]
    if fmt not in ("D2", "D3"):
        raise ValueError(fmt)
    return float(Decimal.from_float(x).quantize(Decimal(1).scaleb(-int(fmt[1])),
                                                 rounding=ROUND_HALF_EVEN))


def margin(group, row):
    v = row["logits"]
    return v[group["donor"] + 3] - v[0]


def compare(group, case, fmt, labels="PMT", include_old=True):
    """Partition inputs by their exported scores, then bound errors within each class."""
    field = str(group["donor"]) * 2
    codes, classes = [], {}
    for label in labels:
        a = case["arms"][label]
        code = tuple(quantize(x, fmt) for axis in SINGLES
                     for x in a[axis]["logits"][int(not include_old):])
        codes.append(code)
        classes.setdefault(code, []).append(label)
    bound = errors = 0
    for same in classes.values():
        rows = [case["arms"][key][field] for key in same]
        values = [margin(group, row) for row in rows]
        top = [row["top"] for row in rows]
        errors += len(top) - max(map(top.count, set(top)))
        bound = max(bound, (max(values) - min(values)) / 2)
    return dict(partition="/".join("".join(x) for x in classes.values()),
                mismatches=sum(len(set(entry)) > 1 for entry in zip(*codes)),
                bound=bound, errors=errors)


def verify(path=DATA):
    if not __debug__:
        raise RuntimeError("Run without -O")
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PIN, "Unexpected evidence file"
    document = json.loads(data)
    assert document["model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert document["dtype"] == "FP32" and document["layers"] == 36
    expected = {
        ("Nick", .58): ["P/M/T", "PMT", "PMT", "PMT", "PMT"],
        ("Nick", .50): ["P/M/T", "PMT", "PMT", "PT/M", "PMT"],
        ("Mike", .43): ["P/M/T", "PMT", "PMT", "PMT", "P/MT"],
    }
    n = 0
    for group in document["groups"]:
        k = group["donor"]
        target = group["ids"][k+3]
        splits = 0
        for case in group["cases"]:
            arms = case["arms"]
            joint = str(k)*2
            for label, arm in arms.items():
                for axis in (*SINGLES,"11","12","21","22","full"):
                    row = arm[axis]
                    scores = row["logits"]
                    assert len(scores) == 6
                    assert all(math.isfinite(x) and struct.unpack(">f", struct.pack(">f", x))[0] == x
                               for x in scores)
                    assert max(scores) == scores[group["ids"].index(row["top"])]
                    assert 0 < math.exp(max(scores) - row["logZ"]) <= 1.00001
                assert arm["history"] == group["layouts"][case["layout"]]["expected"]
                assert arm["full"]["top"] == target
                if label != "T":
                    assert arm["nearest"] == target
                    for kind in ("K","V"):
                        assert len(arm[kind]) == 36
                        assert all(math.isfinite(x) and x >= 0 for x in arm[kind])
                for row in SINGLES:
                    assert arm[row]["top"] == arms["T"][row]["top"]
                for axis in ("00",str(3-k)+"0","0"+str(3-k)):
                    assert arm[axis]["logits"] == arms["T"][axis]["logits"]
            splits += {arms[u][joint]["top"] for u in "PM"} == {target, group["ids"][0]}
            n += 1
            if case["focus"]:
                key = group["person"], case["angle"]
                checks = [compare(group,case,f) for f in FORMATS]
                assert [c["partition"] for c in checks] == expected.pop(key)
                assert checks[1]["errors"] == 1 and checks[0]["bound"] == 0
                print(key, "FP16", checks[1])
                if key == ("Nick", .58):
                    assert checks[0]["mismatches"] == 12
                    assert compare(group, case, "FP32", "PM")["mismatches"] == 11
                    assert abs(checks[1]["bound"]-1.31243515) < 1e-7
                    assert [a[joint]["top"] for a in arms.values()] == [target]+[group["ids"][0]]*2
        assert (len(group["cases"]),splits) == {"Nick":(16,4),"Mike":(8,2)}[group["person"]]
        print(group["person"], splits, "splits /", len(group["cases"]), "recorded settings")
    assert not expected and n == 24
    print("Verified 24 settings, 72 arms, 720 readouts and 3,456 layer measurements.")


if __name__ == "__main__":
    verify()
